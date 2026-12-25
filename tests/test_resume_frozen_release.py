"""IDN002 after a checkout update: the run's own frozen release resumes it with the original code.

Measured end to end on 2026-11-11 (report-only project, macOS): `run --stage reads`, an unrelated
script changed in the checkout, `resume` from the checkout refused with IDN002 in onstart, and
`RELEASE/scripts/pipeline.py resume` finished the run on the original release and identity.
This test keeps the identity half of that path and the advice that points to it.
"""

import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow/scripts"))
from control.config import load_context  # noqa: E402
from control.errors import REGISTRY, render_error  # noqa: E402
from control.identity import IdentityError, begin_attempt, finish_attempt  # noqa: E402
from control.run_identity import scientific_identity  # noqa: E402
from control.release import create_release  # noqa: E402
from control.snapshot import freeze_configuration  # noqa: E402
from control.status import build_report  # noqa: E402

FROZEN_RESUME = "RELEASE/scripts/pipeline.py resume --config CONFIG"


def updated_checkout(release: Path, destination: Path) -> Path:
    """A copy of the release's sources with one execution file of an unrelated module changed."""
    shutil.copytree(release, destination)
    for path in destination.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)
    (destination / "release.json").unlink()
    script = destination / "workflow/scripts/abundance/breadth_filtered.py"
    script.write_text(script.read_text() + "# unrelated change\n")
    return destination


def attempt(config: Path, repo: Path):
    """What the Snakefile's onstart does: freeze, reload the frozen config, begin an attempt."""
    frozen = load_context(freeze_configuration(load_context(config, repo)), repo)
    return frozen.run, begin_attempt(frozen.run, scientific_identity(frozen), frozen.config, repo)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "S1.fna").write_text(">c1\nACGTACGTAC\n")
    (root / "samples.tsv").write_text("sample\tcontigs\nS1\tS1.fna\n")
    config = root / "configs/config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "project": {"id": "frozen", "root": ".."},
                "assay": "metagenome",
                "samples": "samples.tsv",
                "run": {"directory": "runs/one"},
                "modules": {"report": {"enabled": True}},
            }
        )
    )
    return config


def test_checkout_update_refuses_and_the_frozen_release_resumes(tmp_path, project):
    original = create_release(ROOT, tmp_path / "releases")
    run, first = attempt(project, original)
    finish_attempt(run, first, "failed")

    updated = create_release(updated_checkout(original, tmp_path / "checkout"), tmp_path / "releases")
    assert updated != original
    with pytest.raises(IdentityError) as refused:
        attempt(project, updated)
    assert refused.value.code == "IDN002"
    # Snakemake prints only the message, so it must carry the code and the frozen-release route.
    message = str(refused.value)
    assert "[IDN002]" in message and FROZEN_RESUME in message and "errors.md#idn002" in message

    # The path the advice names is where the run's release really is.
    report = build_report(run, project, ROOT)
    assert report["identity"]["release"]["path"] == str(original)
    _, second = attempt(project, original)
    finish_attempt(run, second, "succeeded")
    assert [item["state"] for item in build_report(run, project, ROOT)["attempts"]["all"]] == [
        "failed",
        "succeeded",
    ]


def test_idn002_next_step_separates_upgrade_from_wanted_change(tmp_path):
    next_step = REGISTRY["IDN002"].next_step
    assert FROZEN_RESUME in next_step and "identity.release.path" in next_step
    assert "extend --from-run" in next_step and "add --config CONFIG" in next_step
    lines = render_error(IdentityError("changed", code="IDN002"), run=tmp_path)
    assert f"status --run {tmp_path} --json" in lines[1]
