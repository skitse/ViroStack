"""`--check` of a documentation generator reports a stale page and leaves it alone."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_error_docs  # noqa: E402
import generate_status_schema  # noqa: E402

GENERATORS = [generate_error_docs, generate_status_schema]


@pytest.mark.parametrize("generator", GENERATORS)
def test_check_fails_on_a_stale_page_without_rewriting_it(generator, tmp_path, monkeypatch, capsys):
    page = tmp_path / "page.md"
    page.write_text("stale\n")
    monkeypatch.setattr(generator, "TARGET", page)
    assert generator.main(["--check"]) == 1
    assert page.read_text() == "stale\n"
    assert "is stale; run: python scripts/generate_" in capsys.readouterr().err


@pytest.mark.parametrize("generator", GENERATORS)
def test_written_page_passes_the_check(generator, tmp_path, monkeypatch):
    page = tmp_path / "page.md"
    monkeypatch.setattr(generator, "TARGET", page)
    assert generator.main(["--check"]) == 1  # a missing page is stale too
    assert generator.main([]) == 0
    assert generator.main(["--check"]) == 0
