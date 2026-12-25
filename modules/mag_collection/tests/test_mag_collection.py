"""Explicit multi-focus MAG collection contract and native DAG checks."""

import csv
import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
import sys

sys.path.insert(0, str(ROOT / "workflow/scripts/mag"))
spec = importlib.util.spec_from_file_location("mag_collection", ROOT / "workflow/scripts/mag/collection.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def table(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def setup_focus(root, focus, name, seq, with_hash=True):
    dest = root / focus
    dest.mkdir()
    g = dest / (name + ".fa")
    g.write_text(">original_contig description\n" + seq + "\n")
    fields = ["mag_id", "selected", "completeness", "contamination", "hq_marker_candidate"] + (
        ["genome_sha256"] if with_hash else []
    )
    row = {
        "mag_id": name,
        "selected": "True",
        "completeness": "95",
        "contamination": "2",
        "hq_marker_candidate": "True",
    }
    if with_hash:
        row["genome_sha256"] = hashlib.sha256(g.read_bytes()).hexdigest()
    q = dest / "quality.tsv"
    table(q, fields, [row])
    return g, q


def setup_manifest(root):
    manifest = root / "settings" / "collection.tsv"
    table(
        manifest,
        ["focus_sample", "genomes_dir", "quality_table"],
        [
            {"focus_sample": x, "genomes_dir": x, "quality_table": x + "/quality.tsv"}
            for x in ("focus_a", "focus_b")
        ],
    )
    return manifest


def collect(root, manifest):
    dest = root / "output"
    dest.mkdir(exist_ok=True)
    m.collect(
        manifest, root, dest / "genomes", dest / "quality.tsv", dest / "mapping.tsv", dest / "provenance.json"
    )
    return dest


def test_collect_selected_without_sequence_modification(tmp_path):
    a, _ = setup_focus(tmp_path, "focus_a", "g1", "ACGT", False)
    b, _ = setup_focus(tmp_path, "focus_b", "g2", "TTTT", True)
    out = collect(tmp_path, setup_manifest(tmp_path))
    assert (out / "genomes/g1.fa").read_bytes() == a.read_bytes()
    assert (out / "genomes/g2.fa").read_bytes() == b.read_bytes()
    mapping = rows(out / "mapping.tsv")
    assert [(r["source_sample"], r["original_mag_id"], r["new_mag_id"]) for r in mapping] == [
        ("focus_a", "g1", "g1"),
        ("focus_b", "g2", "g2"),
    ]
    q = rows(out / "quality.tsv")
    assert [r["quality_sequence_binding"] for r in q] == ["id_only_unverified", "sha256_verified"]
    assert q[0]["genome_sha256"] == ""
    assert q[0]["observed_genome_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()


@pytest.mark.parametrize("sequence", ["ACGT", "TTTT"])
def test_duplicate_ids_are_rejected_even_for_same_sequence(tmp_path, sequence):
    setup_focus(tmp_path, "focus_a", "g", "ACGT")
    setup_focus(tmp_path, "focus_b", "g", sequence)
    with pytest.raises(ValueError, match="Duplicate MAG ID across focus"):
        collect(tmp_path, setup_manifest(tmp_path))


def test_missing_quality_and_mismatched_hash_are_rejected(tmp_path):
    a, q = setup_focus(tmp_path, "focus_a", "g1", "ACGT")
    setup_focus(tmp_path, "focus_b", "g2", "TTTT")
    manifest = setup_manifest(tmp_path)
    q.unlink()
    with pytest.raises(ValueError, match="Missing selected-genome directory or quality table"):
        collect(tmp_path, manifest)
    table(
        q,
        ["mag_id", "selected", "completeness", "contamination", "hq_marker_candidate", "genome_sha256"],
        [
            {
                "mag_id": "g1",
                "selected": "True",
                "completeness": "99",
                "contamination": "1",
                "hq_marker_candidate": "True",
                "genome_sha256": "wrong",
            }
        ],
    )
    with pytest.raises(ValueError, match="identity does not match"):
        collect(tmp_path, manifest)


def test_rejects_unselected_or_missing_genome(tmp_path):
    _, q = setup_focus(tmp_path, "focus_a", "g1", "ACGT")
    setup_focus(tmp_path, "focus_b", "g2", "TTTT")
    manifest = setup_manifest(tmp_path)
    data = rows(q)
    data[0]["selected"] = "False"
    table(q, list(data[0]), data)
    with pytest.raises(ValueError, match="Selected quality rows and genome files"):
        collect(tmp_path, manifest)


def test_catalog_explicit_collection_and_conflicts_native_dag(tmp_path):
    exe = shutil.which("snakemake")
    if not exe:
        pytest.skip("Snakemake unavailable")
    setup_focus(tmp_path, "focus_a", "g1", "ACGT")
    setup_focus(tmp_path, "focus_b", "g2", "TTTT")
    manifest = setup_manifest(tmp_path)
    cfg = {
        "schema_version": 1,
        "project": {"id": "fixture", "root": str(tmp_path)},
        "assay": "metagenome",
        "samples": None,
        "run": {"directory": "runs/one"},
        "databases": "databases.yaml",
        "inputs": {},
        "modules": {
            "mag_collection": {
                "enabled": True,
                "parameters": {"manifest": str(manifest.relative_to(tmp_path))},
            },
            "mag_catalog": {"enabled": True, "parameters": {"source": "collection", "taxonomy": False}},
        },
    }
    (tmp_path / "databases.yaml").write_text("{}\n")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    cmd = [
        exe,
        "-s",
        str(ROOT / "workflow/Snakefile"),
        "--configfile",
        str(path),
        "--directory",
        str(tmp_path),
        "--runtime-source-cache-path",
        str(tmp_path / ".cache"),
        "--cores",
        "4",
        "--dry-run",
        "--rerun-triggers",
        "mtime",
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "rule mag_collect_existing:" in run.stdout and "rule mag_dereplicate:" in run.stdout
    assert "rule mag_binner:" not in run.stdout and "rule mag_checkm2:" not in run.stdout
    cfg["modules"]["mag_annotation"] = {
        "enabled": True,
        "parameters": {"tools": {"eggnog": False, "kofam": False}},
    }
    path.write_text(yaml.safe_dump(cfg))
    annotated = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert annotated.returncode == 0, annotated.stdout + annotated.stderr
    assert "rule mag_genes:" in annotated.stdout
    del cfg["modules"]["mag_annotation"]
    catalog = cfg["modules"].pop("mag_catalog")
    path.write_text(yaml.safe_dump(cfg))
    isolated = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert isolated.returncode == 0, isolated.stdout + isolated.stderr
    assert "rule mag_collect_existing:" in isolated.stdout and "rule mag_dereplicate:" not in isolated.stdout
    cfg["modules"]["mag_catalog"] = catalog
    cfg["inputs"]["mags"] = "focus_a"
    path.write_text(yaml.safe_dump(cfg))
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert run.returncode != 0 and "Conflicting MAG catalog sources" in run.stdout + run.stderr


def test_unverified_quality_binding_is_not_accepted_or_upgraded(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "workflow/scripts/mag"))
    spec = importlib.util.spec_from_file_location(
        "mag_operations_collection", ROOT / "workflow/scripts/mag/operations.py"
    )
    operations = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operations)
    setup_focus(tmp_path, "focus_a", "g1", "ACGT", False)
    setup_focus(tmp_path, "focus_b", "g2", "TTTT")
    out = collect(tmp_path, setup_manifest(tmp_path))
    with pytest.raises(ValueError, match="binding is unverified"):
        operations.genome_info(out / "genomes", out / "quality.tsv", tmp_path / "genomeInfo.csv")
    # Even an erroneously populated hash must not upgrade an explicitly unverified binding.
    data = rows(out / "quality.tsv")
    data[0]["genome_sha256"] = data[0]["observed_genome_sha256"]
    table(out / "quality.tsv", list(data[0]), data)
    single = tmp_path / "again.tsv"
    table(
        single,
        ["focus_sample", "genomes_dir", "quality_table"],
        [{"focus_sample": "again", "genomes_dir": "output/genomes", "quality_table": "output/quality.tsv"}],
    )
    second = tmp_path / "second"
    second.mkdir()
    m.collect(
        single,
        tmp_path,
        second / "genomes",
        second / "quality.tsv",
        second / "mapping.tsv",
        second / "provenance.json",
    )
    assert rows(second / "quality.tsv")[0]["quality_sequence_binding"] == "id_only_unverified"
    assert rows(second / "quality.tsv")[0]["genome_sha256"] == ""


def test_hash_verified_collection_passes_catalog_input_guard(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "mag_operations_verified", ROOT / "workflow/scripts/mag/operations.py"
    )
    operations = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operations)
    setup_focus(tmp_path, "focus_a", "g1", "ACGT")
    setup_focus(tmp_path, "focus_b", "g2", "TTTT")
    out = collect(tmp_path, setup_manifest(tmp_path))
    info = tmp_path / "genomeInfo.csv"
    operations.genome_info(out / "genomes", out / "quality.tsv", info)
    assert len(list(csv.DictReader(info.open()))) == 2


def test_empty_genome_sequence_is_not_a_completed_input(tmp_path):
    g, q = setup_focus(tmp_path, "focus_a", "g1", "ACGT")
    setup_focus(tmp_path, "focus_b", "g2", "TTTT")
    g.write_text(">c\n")
    data = rows(q)
    data[0]["genome_sha256"] = hashlib.sha256(g.read_bytes()).hexdigest()
    table(q, list(data[0]), data)
    with pytest.raises(ValueError, match="Empty or malformed FASTA"):
        collect(tmp_path, setup_manifest(tmp_path))


def candidate_input(root, focus, genomes):
    folder = root / focus
    folder.mkdir()
    data = []
    for name, contig in genomes.items():
        (folder / (name + ".fa")).write_text(">" + contig + "\nACGT\n")
        data.append({"contig_id": contig, "mag_id": name, "dastool_bin": "native_" + name})
    mapping = folder / "contigs.tsv"
    table(mapping, ["contig_id", "mag_id", "dastool_bin"], data)
    return folder, mapping


def candidates_manifest(root):
    manifest = root / "configs/candidates.tsv"
    table(
        manifest,
        ["focus_sample", "genomes_dir", "contig_map"],
        [
            {"focus_sample": s, "genomes_dir": s, "contig_map": s + "/contigs.tsv"}
            for s in ("focus_a", "focus_b")
        ],
    )
    return manifest


def run_candidates(root, manifest):
    out = root / "candidates_out"
    out.mkdir(exist_ok=True)
    m.collect_candidates(
        manifest, root, out / "genomes", out / "sources.tsv", out / "contigs.tsv", out / "provenance.json"
    )
    return out


def test_candidates_and_qc_drep_promotion_cover_all_states(tmp_path):
    candidate_input(tmp_path, "focus_a", {"a": "ca", "b": "cb"})
    candidate_input(tmp_path, "focus_b", {"c": "cc", "d": "cd"})
    out = run_candidates(tmp_path, candidates_manifest(tmp_path))
    assert (out / "genomes/a.fa").read_bytes() == (tmp_path / "focus_a/a.fa").read_bytes()
    assert {r["source_sample"] for r in rows(out / "contigs.tsv")} == {"focus_a", "focus_b"}
    quality = tmp_path / "quality.tsv"
    table(quality, ["mag_id", "selected"], [{"mag_id": x, "selected": str(x != "d")} for x in "abcd"])
    drep = tmp_path / "drep.tsv"
    table(
        drep,
        ["candidate_id", "cluster_id", "representative_id", "status", "filter_reason"],
        [
            {"candidate_id": "a", "cluster_id": "1_1", "representative_id": "a", "status": "representative"},
            {"candidate_id": "b", "cluster_id": "1_1", "representative_id": "a", "status": "member"},
            {
                "candidate_id": "c",
                "cluster_id": "",
                "representative_id": "",
                "status": "dRep_filtered",
                "filter_reason": "length",
            },
        ],
    )
    spec = importlib.util.spec_from_file_location("mag_promotion", ROOT / "workflow/scripts/mag/promotion.py")
    promotion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promotion)
    promotion.promote(
        out / "sources.tsv",
        out / "contigs.tsv",
        quality,
        drep,
        tmp_path / "all.tsv",
        tmp_path / "all_contigs.tsv",
        candidate_quality_out=tmp_path / "candidate_quality.tsv",
        representative_quality_out=tmp_path / "mag_quality.tsv",
        representative_contigs_out=tmp_path / "representative_contigs.tsv",
    )
    assert (tmp_path / "candidate_quality.tsv").read_bytes() == quality.read_bytes()
    assert [r["mag_id"] for r in rows(tmp_path / "mag_quality.tsv")] == ["a"]
    assert rows(tmp_path / "representative_contigs.tsv") == [
        {
            "contig_id": "ca",
            "mag_id": "a",
            "dastool_bin": "native_a",
            "candidate_mag_id": "a",
            "source_sample": "focus_a",
            "source_assembly_binding": "not_verified",
        }
    ]
    result = {r["candidate_mag_id"]: r for r in rows(tmp_path / "all.tsv")}
    assert [result[x]["status"] for x in "abcd"] == [
        "representative",
        "redundant",
        "dRep_filtered",
        "QC_rejected",
    ]
    assert result["c"]["source_sample"] == "focus_b" and len(rows(tmp_path / "all_contigs.tsv")) == 4
    table(drep, ["candidate_id", "cluster_id", "representative_id", "status", "filter_reason"], [])
    with pytest.raises(ValueError, match="dRep membership and selected"):
        promotion.promote(
            out / "sources.tsv",
            out / "contigs.tsv",
            quality,
            drep,
            tmp_path / "all.tsv",
            tmp_path / "all_contigs.tsv",
        )


def test_candidate_mapping_must_match_fasta_and_unique_across_focus(tmp_path):
    candidate_input(tmp_path, "focus_a", {"a": "same"})
    candidate_input(tmp_path, "focus_b", {"b": "same"})
    manifest = candidates_manifest(tmp_path)
    with pytest.raises(ValueError, match="Duplicate/empty pooled contig"):
        run_candidates(tmp_path, manifest)
    (tmp_path / "focus_b/b.fa").write_text(">other\nACGT\n")
    table(
        tmp_path / "focus_b/contigs.tsv",
        ["contig_id", "mag_id", "dastool_bin"],
        [{"contig_id": "bad", "mag_id": "b", "dastool_bin": "n"}],
    )
    with pytest.raises(ValueError, match="FASTA/map contigs mismatch"):
        run_candidates(tmp_path, manifest)


def test_candidate_duplicate_mag_ids_are_rejected(tmp_path):
    candidate_input(tmp_path, "focus_a", {"same": "one"})
    candidate_input(tmp_path, "focus_b", {"same": "two"})
    with pytest.raises(ValueError, match="Duplicate MAG ID"):
        run_candidates(tmp_path, candidates_manifest(tmp_path))


def test_all_qc_rejected_still_have_candidate_provenance(tmp_path):
    candidate_input(tmp_path, "focus_a", {"a": "ca"})
    candidate_input(tmp_path, "focus_b", {"b": "cb"})
    out = run_candidates(tmp_path, candidates_manifest(tmp_path))
    q = tmp_path / "q.tsv"
    table(q, ["mag_id", "selected"], [{"mag_id": x, "selected": "False"} for x in "ab"])
    d = tmp_path / "d.tsv"
    table(d, ["candidate_id", "cluster_id", "representative_id", "status", "filter_reason"], [])
    spec = importlib.util.spec_from_file_location(
        "mag_promotion_empty", ROOT / "workflow/scripts/mag/promotion.py"
    )
    promotion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promotion)
    promotion.promote(
        out / "sources.tsv",
        out / "contigs.tsv",
        q,
        d,
        tmp_path / "all.tsv",
        tmp_path / "all_contigs.tsv",
        tmp_path / "audit.json",
        tmp_path / "candidate_quality.tsv",
        tmp_path / "rep_quality.tsv",
        tmp_path / "rep_contigs.tsv",
    )
    assert (tmp_path / "candidate_quality.tsv").read_bytes() == q.read_bytes()
    assert rows(tmp_path / "rep_quality.tsv") == [] and rows(tmp_path / "rep_contigs.tsv") == []
    assert {r["status"] for r in rows(tmp_path / "all.tsv")} == {"QC_rejected"}
    assert (tmp_path / "audit.json").is_file()


def test_candidate_collection_quality_catalog_native_dag(tmp_path):
    exe = shutil.which("snakemake")
    if not exe:
        pytest.skip("Snakemake unavailable")
    candidate_input(tmp_path, "focus_a", {"a": "ca"})
    candidate_input(tmp_path, "focus_b", {"b": "cb"})
    manifest = candidates_manifest(tmp_path)
    for db in ("checkm2", "gunc"):
        (tmp_path / db).mkdir()
    (tmp_path / "databases.yaml").write_text(
        yaml.safe_dump({x: {"path": x, "version": "fixture"} for x in ("checkm2", "gunc")})
    )
    cfg = {
        "schema_version": 1,
        "project": {"id": "fixture", "root": str(tmp_path)},
        "assay": "metagenome",
        "samples": None,
        "run": {"directory": "runs/one"},
        "databases": "databases.yaml",
        "inputs": {},
        "modules": {
            "mag_collection": {
                "enabled": True,
                "parameters": {"mode": "candidates", "manifest": str(manifest.relative_to(tmp_path))},
            },
            "mag_quality": {"enabled": True, "parameters": {"source": "collection"}},
            "mag_catalog": {"enabled": True, "parameters": {"taxonomy": False}},
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    cmd = [
        exe,
        "-s",
        str(ROOT / "workflow/Snakefile"),
        "--configfile",
        str(path),
        "--directory",
        str(tmp_path),
        "--runtime-source-cache-path",
        str(tmp_path / ".cache"),
        "--cores",
        "4",
        "--dry-run",
        "--rerun-triggers",
        "mtime",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in (
        "mag_collect_candidates",
        "mag_checkm2",
        "mag_gunc",
        "mag_select",
        "mag_dereplicate",
        "mag_candidate_promotion",
    ):
        assert "rule " + name + ":" in result.stdout
    assert "rule mag_binner:" not in result.stdout and "rule mag_import_candidates:" not in result.stdout
    cfg["inputs"]["mags"] = "focus_a"
    path.write_text(yaml.safe_dump(cfg))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert result.returncode != 0 and "Conflicting MAG quality sources" in result.stdout + result.stderr


def test_candidate_assembly_membership_verified_or_explicitly_unknown(tmp_path):
    import json

    candidate_input(tmp_path, "focus_a", {"a": "renamed"})
    candidate_input(tmp_path, "focus_b", {"b": "other"})
    assembly = tmp_path / "assembly.fa"
    assembly.write_text(">original_id\nacgt\n>unrelated\nGGGG\n")
    manifest = tmp_path / "manifest.tsv"
    table(
        manifest,
        ["focus_sample", "genomes_dir", "contig_map", "assembly_fasta"],
        [
            {
                "focus_sample": "focus_a",
                "genomes_dir": "focus_a",
                "contig_map": "focus_a/contigs.tsv",
                "assembly_fasta": "assembly.fa",
            },
            {
                "focus_sample": "focus_b",
                "genomes_dir": "focus_b",
                "contig_map": "focus_b/contigs.tsv",
                "assembly_fasta": "",
            },
        ],
    )
    out = run_candidates(tmp_path, manifest)
    bindings = {r["new_mag_id"]: r["source_assembly_binding"] for r in rows(out / "sources.tsv")}
    assert bindings == {"a": "sequence_membership_verified", "b": "not_verified"}
    assert {r["mag_id"]: r["source_assembly_binding"] for r in rows(out / "contigs.tsv")} == bindings
    provenance = json.loads((out / "provenance.json").read_text())
    assert (
        provenance["focus_inputs"][0]["assembly_fasta_sha256"]
        == hashlib.sha256(assembly.read_bytes()).hexdigest()
    )
    assert "assembly_fasta" not in provenance["focus_inputs"][1]
    assert (
        "does not establish historical stage or sample attribution"
        in provenance["assembly_binding_semantics"]
    )
    quality = tmp_path / "quality.tsv"
    table(quality, ["mag_id", "selected"], [{"mag_id": x, "selected": "True"} for x in ("a", "b")])
    membership = tmp_path / "membership.tsv"
    table(
        membership,
        ["candidate_id", "cluster_id", "representative_id", "status", "filter_reason"],
        [
            {"candidate_id": "a", "cluster_id": "x", "representative_id": "a", "status": "representative"},
            {"candidate_id": "b", "cluster_id": "y", "representative_id": "b", "status": "representative"},
        ],
    )
    spec = importlib.util.spec_from_file_location(
        "promotion_binding", ROOT / "workflow/scripts/mag/promotion.py"
    )
    promotion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promotion)
    promotion.promote(
        out / "sources.tsv",
        out / "contigs.tsv",
        quality,
        membership,
        tmp_path / "promoted.tsv",
        tmp_path / "contigs.tsv",
        candidate_quality_out=tmp_path / "candidate-q.tsv",
        representative_quality_out=tmp_path / "rep-q.tsv",
        representative_contigs_out=tmp_path / "rep-contigs.tsv",
    )
    assert {
        r["candidate_mag_id"]: r["source_assembly_binding"] for r in rows(tmp_path / "promoted.tsv")
    } == bindings
    assert {
        r["candidate_mag_id"]: r["source_assembly_binding"] for r in rows(tmp_path / "rep-contigs.tsv")
    } == bindings


def test_candidate_assembly_mismatch_fails_without_published_outputs(tmp_path):
    candidate_input(tmp_path, "focus_a", {"a": "same_id"})
    assembly = tmp_path / "assembly.fa"
    assembly.write_text(">same_id\nTTTT\n")
    manifest = tmp_path / "manifest.tsv"
    table(
        manifest,
        ["focus_sample", "genomes_dir", "contig_map", "assembly_fasta"],
        [
            {
                "focus_sample": "focus_a",
                "genomes_dir": "focus_a",
                "contig_map": "focus_a/contigs.tsv",
                "assembly_fasta": "assembly.fa",
            }
        ],
    )
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="sequence absent from supplied assembly"):
        m.collect_candidates(
            manifest,
            tmp_path,
            out / "genomes",
            out / "sources.tsv",
            out / "contigs.tsv",
            out / "provenance.json",
        )
    assert not (out / "sources.tsv").exists() and not (out / "genomes").exists()
    assembly.write_text(">x\nACGT\n>x\nACGT\n")
    with pytest.raises(ValueError, match="duplicate assembly"):
        m.collect_candidates(
            manifest,
            tmp_path,
            out / "genomes",
            out / "sources.tsv",
            out / "contigs.tsv",
            out / "provenance.json",
        )


def test_legacy_promotion_does_not_upgrade_assembly_claim(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "promotion_legacy_binding", ROOT / "workflow/scripts/mag/promotion.py"
    )
    promotion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promotion)
    sources = tmp_path / "sources.tsv"
    table(sources, ["source_sample", "new_mag_id"], [{"source_sample": "s", "new_mag_id": "m"}])
    contigs = tmp_path / "contigs.tsv"
    table(
        contigs,
        ["contig_id", "mag_id", "dastool_bin", "source_sample"],
        [{"contig_id": "c", "mag_id": "m", "dastool_bin": "b", "source_sample": "s"}],
    )
    quality = tmp_path / "quality.tsv"
    table(quality, ["mag_id", "selected"], [{"mag_id": "m", "selected": "True"}])
    membership = tmp_path / "membership.tsv"
    table(
        membership,
        ["candidate_id", "cluster_id", "representative_id", "status", "filter_reason"],
        [{"candidate_id": "m", "cluster_id": "1", "representative_id": "m", "status": "representative"}],
    )
    promotion.promote(
        sources, contigs, quality, membership, tmp_path / "mapping.tsv", tmp_path / "out-contigs.tsv"
    )
    assert rows(tmp_path / "mapping.tsv")[0]["source_assembly_binding"] == "not_verified"
    assert rows(tmp_path / "out-contigs.tsv")[0]["source_assembly_binding"] == "not_verified"
    table(
        contigs,
        ["contig_id", "mag_id", "dastool_bin", "source_sample", "source_assembly_binding"],
        [
            {
                "contig_id": "c",
                "mag_id": "m",
                "dastool_bin": "b",
                "source_sample": "s",
                "source_assembly_binding": "sequence_membership_verified",
            }
        ],
    )
    with pytest.raises(ValueError, match="assembly binding mismatch"):
        promotion.promote(
            sources, contigs, quality, membership, tmp_path / "mapping.tsv", tmp_path / "out-contigs.tsv"
        )


def test_candidate_assembly_is_declared_input_and_changes_run_identity(tmp_path):
    import json, os

    exe = shutil.which("snakemake")
    if not exe:
        pytest.skip("Snakemake unavailable")
    candidate_input(tmp_path, "focus_a", {"a": "renamed"})
    assembly = tmp_path / "assembly.fa"
    assembly.write_text(">original\nACGT\n")
    manifest = tmp_path / "manifest.tsv"
    table(
        manifest,
        ["focus_sample", "genomes_dir", "contig_map", "assembly_fasta"],
        [
            {
                "focus_sample": "focus_a",
                "genomes_dir": "focus_a",
                "contig_map": "focus_a/contigs.tsv",
                "assembly_fasta": "assembly.fa",
            }
        ],
    )
    config = {
        "schema_version": 1,
        "project": {"id": "fixture", "root": str(tmp_path)},
        "assay": "metagenome",
        "samples": None,
        "run": {"directory": "runs/one"},
        "modules": {
            "mag_collection": {
                "enabled": True,
                "parameters": {"mode": "candidates", "manifest": "manifest.tsv"},
            }
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    inspect = tmp_path / "inspect.json"
    cmd = [
        exe,
        "-s",
        str(ROOT / "workflow/Snakefile"),
        "--configfile",
        str(path),
        "--directory",
        str(tmp_path),
        "--runtime-source-cache-path",
        str(tmp_path / "cache"),
        "--cores",
        "1",
        "--dry-run",
        "--rerun-triggers",
        "mtime",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=dict(os.environ, VIROME_INSPECT_FILE=str(inspect)),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads(inspect.read_text())
    assert str(assembly.resolve()) in info["input_paths"]
    sys.path.insert(0, str(ROOT / "workflow/scripts"))
    from control.config import load_context
    from control.run_identity import scientific_identity

    ctx = load_context(path, ROOT)
    # Register the exact parsed rule inputs as the Snakefile does.
    for _, directory, mapping, files, source_assembly in m.collection_inputs(
        manifest, tmp_path, "candidates"
    ):
        for item in (directory, mapping, *files, *([source_assembly] if source_assembly else [])):
            ctx.data_path(str(item))
    before = scientific_identity(ctx)
    assembly.write_text(">original\nTTTT\n")
    after = scientific_identity(ctx)
    assert before["input_contents"] != after["input_contents"]
