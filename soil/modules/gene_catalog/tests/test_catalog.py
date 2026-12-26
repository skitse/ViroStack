import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]
import catalog as g  # noqa: E402
import community as c  # noqa: E402
import run  # noqa: E402
import simulate as sim  # noqa: E402


def go(folder, contigs=None, reads=None, **settings):
    command = [sys.executable, str(HERE.parent / "run.py"), "--out", str(folder / "out")]
    command += [
        "--input",
        f"contigs={contigs or folder / 'contigs'}",
        "--input",
        f"reads={reads or folder / 'reads'}",
    ]
    if (folder / "ko.tsv").exists():
        command += ["--input", f"annotation={folder / 'ko.tsv'}"]
    for name, value in settings.items():
        command += ["--set", f"{name}={value}"]
    done = subprocess.run(command, capture_output=True, text=True)
    record = folder / "out/summary.json"
    return done, json.loads(record.read_text(encoding="utf-8")) if record.exists() else None


def table(folder, name):
    return pd.read_csv(folder / "out" / name, sep="\t", index_col=0)


def folders(tmp_path):
    for name in ("contigs", "reads"):
        (tmp_path / name).mkdir()
    return tmp_path


def on_gene(position, start, end, length=150):
    """Bases of a read at ``position`` that lie on the gene."""
    return min(position + length, end) - max(position, start)


def test_every_gene_gets_the_reads_it_should(tmp_path):
    rng = np.random.default_rng(1)
    folders(tmp_path)
    sequence, places = sim.genome(rng, 15)
    hidden = "".join(rng.choice(list("ACGT"), 8000))
    pairs = sim.reads(rng, sequence, 3000)
    (tmp_path / "contigs/土样 1.fa").write_text(f">k141_1 multi=3\n{sequence}\n", encoding="ascii")
    sim.write_reads(tmp_path / "reads", "土样 1", pairs + sim.reads(rng, hidden, 1000))
    done, record = go(tmp_path)
    assert done.returncode == 0, done.stderr
    genes, counts = table(tmp_path, "genes.tsv"), table(tmp_path, "counts.tsv")
    ends = {end: start for start, end in places} | {-start: end for start, end in places}
    right = 0
    for name, row in genes.iterrows():
        start, end = row["start"] - 1, row["end"]
        # Prodigal may choose another start codon; the stop codon names the gene
        right += end in ends if row["strand"] == "+" else -start in ends
        truth = sum(on_gene(p, start, end) >= 75 for pair in pairs for p in pair[:2])
        assert counts.loc[name, "土样 1"] == pytest.approx(truth, abs=max(3, 0.03 * truth))
    assert right >= 14
    share = table(tmp_path, "samples.tsv").loc["土样 1"]
    assert share["reads"] == 8000 and share["reads_counted"] == counts["土样 1"].sum()
    assert share["reads_counted_share"] < 0.75
    # Evenly covered genes have equal abundance whatever their length
    tpm = table(tmp_path, "tpm.tsv")["土样 1"]
    assert tpm.sum() == pytest.approx(1e6, abs=1)
    assert tpm.std() / tpm.mean() < 0.12
    assert abs(np.corrcoef(tpm, genes.loc[tpm.index, "length"])[0, 1]) < 0.6


def test_alleles_are_merged_and_relatives_are_not(tmp_path):
    rng = np.random.default_rng(2)
    folders(tmp_path)
    sequence, _ = sim.genome(rng, 8, 150, 300)
    versions = {"a": sequence, "b": sim.mutate(rng, sequence, 0.02), "c": sim.mutate(rng, sequence, 0.15)}
    for name in "ab":
        (tmp_path / f"contigs/{name}.fna").write_text(f">x\n{versions[name]}\n")
        sim.write_reads(tmp_path / "reads", name, sim.reads(rng, versions[name], 400 if name == "a" else 800))
    sim.write_reads(tmp_path / "reads", "c", sim.reads(rng, versions["c"], 400))
    done, record = go(tmp_path)
    genes = table(tmp_path, "genes.tsv")
    whole = genes[genes["length"] >= 450]
    assert len(whole) == 8 and (whole["found_in_assemblies"] == 2).all()
    members = table(tmp_path, "members.tsv")
    assert set(members["represented_by"]) == set(genes.index)
    # Only b, sequenced twice as deep, has twice the reads; in reads per million they are equal
    assert table(tmp_path, "counts.tsv")[["a", "b"]].sum().tolist() == pytest.approx([640, 1280], rel=0.12)
    per = table(tmp_path, "per_million_reads.tsv").sum()
    assert per["a"] == pytest.approx(per["b"], rel=0.05)
    # A relative at 85% identity is another gene
    assert table(tmp_path, "samples.tsv").loc["c", "reads_counted_share"] < 0.1
    assert any("c 有测序数据但没有组装结果" in x["zh"] for x in record["limits"])


def test_scaling_by_hand():
    counts = pd.DataFrame({"s": [10, 10, 0], "t": [0, 0, 0]}, index=list("abc"))
    tpm, per = run.scale(
        counts, pd.Series([1000, 500, 100], index=list("abc")), pd.Series({"s": 2e6, "t": 1e6})
    )
    assert tpm["s"].tolist() == pytest.approx([1e6 / 3, 2e6 / 3, 0])
    assert per["s"].tolist() == [5, 10, 0]
    assert tpm["t"].isna().all() and (per["t"] == 0).all()


def test_which_alignments_count():
    def line(read, start, end, gene, matches, length, quality=60):
        return "\t".join(
            map(str, [read, 100, start, end, "+", gene, 900, 0, 100, matches, length, quality, "tp:A:P"])
        )

    counts = {}
    lines = [
        line("r1", 0, 100, "a", 99, 100),
        line("r1", 60, 100, "b", 40, 40),  # a second piece of the same read
        line("r2", 0, 49, "a", 49, 49),  # under half of the read
        line("r3", 50, 100, "a", 50, 50, 0),
        line("r4", 0, 100, "b", 94, 100),  # too different
        "r5\t100\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0",
    ]
    assert g.tally(lines, counts) == (2, 1) and counts == {"a": 2}


def test_file_names(tmp_path):
    for name in ("A_1.fastq.gz", "A_2.fastq.gz", "B_R1_001.fq", "B_R2_001.fq", "C.fastq", "notes.txt"):
        (tmp_path / name).touch()
    assert {k: len(v) for k, v in g.read_files(tmp_path).items()} == {"A": 2, "B": 2, "C": 1}
    (tmp_path / "D_2.fq").touch()
    with pytest.raises(c.TableError, match="only its second"):
        g.read_files(tmp_path)
    with pytest.raises(c.TableError, match="no FASTA"):
        g.contig_files(tmp_path)


def test_mistakes_are_explained(tmp_path):
    rng = np.random.default_rng(3)
    folders(tmp_path)
    (tmp_path / "contigs/a.fa").write_text(">x\n" + sim.genome(rng, 3)[0] + "\n")
    both = "".join(f"@r{i}/{m}\nACGT\n+\nIIII\n" for i in range(3) for m in (1, 2))
    with gzip.open(tmp_path / "reads/a.fastq.gz", "wt") as handle:
        handle.write(both)
    done, _ = go(tmp_path)
    assert done.returncode and "both mates" in done.stderr.splitlines()[-1]
    (tmp_path / "reads/a.fastq.gz").unlink()
    (tmp_path / "reads/a.fastq").write_text("not reads\n")
    done, _ = go(tmp_path)
    assert done.returncode and "not a FASTQ" in done.stderr.splitlines()[-1]
    (tmp_path / "reads/a.fastq").unlink()
    (tmp_path / "contigs/b.fa").write_text(">y\nACGT\n")
    sim.write_reads(tmp_path / "reads", "z", sim.reads(rng, "ACGT" * 200, 5))
    done, _ = go(tmp_path)
    assert done.returncode and "no sample has both" in done.stderr.splitlines()[-1]


def test_nothing_assembled(tmp_path):
    folders(tmp_path)
    (tmp_path / "contigs/a.fa").write_text(">x\n" + "ACGT" * 50 + "\n")
    sim.write_reads(tmp_path / "reads", "a", sim.reads(np.random.default_rng(1), "ACGT" * 200, 5))
    done, record = go(tmp_path)
    assert record["state"] == "not_applicable"
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["summary.json"]


def test_one_assembly_of_all_samples_and_annotation(tmp_path):
    rng = np.random.default_rng(4)
    folders(tmp_path)
    sequence, _ = sim.genome(rng, 6)
    (tmp_path / "contigs/coassembly.fa").write_text(f">x\n{sequence}\n")
    for name, pairs in (("a", 300), ("b", 600)):
        sim.write_reads(tmp_path / "reads", name, sim.reads(rng, sequence, pairs))
    (tmp_path / "ko.tsv").write_text(
        "gene\tKO\n* g1\tK00001\ng1\tK00002\ng2\tko:K00002\ng3\t-\ng999\tK00003\n".replace("* ", "*\t")
    )
    done, record = go(tmp_path)
    assert done.returncode == 0, done.stderr
    tpm, ko = table(tmp_path, "tpm.tsv"), table(tmp_path, "ko.tsv")
    assert list(ko.index) == ["K00001", "K00002"]
    assert ko.loc["K00002"].to_numpy() == pytest.approx(tpm.loc[["g1", "g2"]].sum().to_numpy())
    assert any("1 行的基因编号不在目录里" in x["zh"] for x in record["limits"])
    assert not any("没有组装结果" in x["zh"] for x in record["limits"])
