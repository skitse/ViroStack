"""Files, gene prediction, clustering and read counting; each step runs the published tool."""

import gzip
import re
import subprocess
from pathlib import Path

import community as c

FASTA = re.compile(r"\.(fa|fna|fasta|fas)(\.gz)?$", re.I)
FASTQ = re.compile(r"\.(fq|fastq)(\.gz)?$", re.I)
MATE = re.compile(r"[._-]R?([12])(_001)?$")
MIN_IDENTITY = 0.95
MIN_OVERLAP = 0.5


def opened(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def contig_files(folder):
    """{sample: FASTA file}."""
    folder = Path(folder)
    files = [folder] if folder.is_file() else sorted(p for p in folder.iterdir() if FASTA.search(p.name))
    if not files:
        raise c.TableError(
            f"{folder}: no FASTA files (names must end in .fa, .fna or .fasta, optionally .gz)"
        )
    result = {}
    for path in files:
        name = FASTA.sub("", path.name)
        if name in result:
            raise c.TableError(f"{folder}: two files for sample {name}")
        result[name] = path
    return result


def read_files(folder):
    """{sample: [one or two FASTQ files]}."""
    folder = Path(folder)
    files = [folder] if folder.is_file() else sorted(p for p in folder.iterdir() if FASTQ.search(p.name))
    if not files:
        raise c.TableError(f"{folder}: no FASTQ files (names must end in .fastq or .fq, optionally .gz)")
    result = {}
    for path in files:
        stem = FASTQ.sub("", path.name)
        mate = MATE.search(stem)
        name = stem[: mate.start()] if mate else stem
        slot = result.setdefault(name, {})
        key = mate.group(1) if mate else "single"
        if key in slot:
            raise c.TableError(
                f"{folder}: two files for sample {name}, both {path.name.replace(name, '...')}"
            )
        slot[key] = path
    for name, slot in result.items():
        if len(slot) > 1 and "single" in slot:
            raise c.TableError(f"{folder}: sample {name} has both paired and single files")
        if len(slot) == 1 and "2" in slot:
            raise c.TableError(f"{folder}: sample {name} has only its second file")
    return {name: [slot[k] for k in sorted(slot)] for name, slot in result.items()}


def first_reads(path):
    """Checks the start of a FASTQ file and tells whether both mates lie in it, one after the other."""
    names = []
    with opened(path) as handle:
        for _ in range(2):
            lines = [handle.readline().rstrip("\n") for _ in range(4)]
            if not lines[0]:
                break
            if not lines[0].startswith("@") or not lines[2].startswith("+") or len(lines[1]) != len(lines[3]):
                raise c.TableError(f"{path}: not a FASTQ file")
            names.append(re.sub(r"/[12]$", "", lines[0].split()[0]))
    return len(names) == 2 and names[0] == names[1]


def run(command, what):
    done = subprocess.run([str(x) for x in command], capture_output=True, text=True)
    if done.returncode:
        raise c.TableError(f"{what} failed: {(done.stderr or done.stdout).strip()[-600:]}")
    return done


def write_contigs(files, shortest, out):
    """All contigs in one file under plain names. {number: (sample, contig)} and per-sample tallies."""
    origin, tally = {}, {}
    with open(out, "w", encoding="ascii") as target:
        for sample, path in files.items():
            kept = bases = short = 0
            name, parts = None, []

            def finish(name, parts, sample=sample):
                nonlocal kept, bases, short
                if name is None:
                    return
                sequence = "".join(parts).upper()
                if len(sequence) < shortest:
                    short += 1
                    return
                kept, bases = kept + 1, bases + len(sequence)
                number = len(origin) + 1
                origin[number] = (sample, name)
                target.write(f">c{number}\n{sequence}\n")

            with opened(path) as handle:
                for line in handle:
                    if line.startswith(">"):
                        finish(name, parts)
                        name, parts = (line[1:].split() or [""])[0], []
                    elif name is None and line.strip():
                        raise c.TableError(f"{path}: not a FASTA file")
                    else:
                        parts.append(line.strip())
            finish(name, parts)
            tally[sample] = {"contigs": kept, "contig_bases": bases, "short_contigs": short}
    return origin, tally


def fasta(path):
    """(header, sequence) one by one."""
    header, parts = None, []
    with open(path, encoding="ascii") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header, parts = line[1:].rstrip("\n"), []
            else:
                parts.append(line.strip())
    if header is not None:
        yield header, "".join(parts)


def predict(contigs, origin, shortest, threads, work):
    """Genes on every contig (Prodigal's metagenome mode), renamed g1, g2, ...; rows for the gene table."""
    command = ["pyrodigal", "-p", "meta", "-j", threads, "-i", contigs, "-f", "gff"]
    command += ["-o", work / "genes.gff", "-d", work / "raw.fna", "-a", work / "raw.faa"]
    run(command, "gene prediction (Pyrodigal)")
    rows = []
    with open(work / "all.fna", "w") as nucleotides, open(work / "all.faa", "w") as proteins:
        for (header, gene), (same, protein) in zip(fasta(work / "raw.fna"), fasta(work / "raw.faa")):
            if header.split()[0] != same.split()[0]:
                raise RuntimeError("Pyrodigal wrote its genes and proteins in different orders")
            if len(gene) < shortest:
                continue
            name, start, end, strand, notes = [x.strip() for x in header.split("#")]
            sample, contig = origin[int(name.rsplit("_", 1)[0][1:])]
            partial = re.search(r"partial=(\d\d)", notes).group(1) != "00"
            gene_id = f"g{len(rows) + 1}"
            rows.append(
                {
                    "gene": gene_id,
                    "sample": sample,
                    "contig": contig,
                    "start": int(start),
                    "end": int(end),
                    "strand": "+" if strand == "1" else "-",
                    "partial": partial,
                }
            )
            nucleotides.write(f">{gene_id}\n{gene}\n")
            proteins.write(f">{gene_id}\n{protein.rstrip('*')}\n")
    return rows


def cluster(work, identity, coverage, threads):
    """{gene: representative}; the longest gene of a cluster represents it."""
    command = ["mmseqs", "easy-linclust", work / "all.fna", work / "clusters", work / "tmp"]
    command += ["--min-seq-id", identity, "-c", coverage, "--cov-mode", 1, "--cluster-mode", 2]
    command += ["--kmer-per-seq", 80, "--threads", threads, "-v", 1]
    run(command, "clustering (MMseqs2)")
    with open(work / "clusters_cluster.tsv", encoding="ascii") as handle:
        return {member: rep for rep, member in (line.rstrip("\n").split("\t") for line in handle)}


def tally(lines, counts):
    """Adds the reads of PAF lines to ``counts``; returns (mapped, ambiguous).

    A read counts for the gene of its best alignment when at least half of the read lies on it at 95%
    identity. With half as the limit, the number of positions a read can start from equals the length of the
    gene, so counts are proportional to length even though reads hang over the ends.
    """
    mapped = ambiguous = 0
    last = None
    for line in lines:
        part = line.split("\t")
        read, gene = part[0], part[5]
        if gene == "*" or read == last:
            continue
        last = read  # the first line of a read is its best alignment
        matches, length = int(part[9]), int(part[10])
        if int(part[3]) - int(part[2]) < MIN_OVERLAP * int(part[1]) or matches < MIN_IDENTITY * length:
            continue
        counts[gene] = counts.get(gene, 0) + 1
        mapped += 1
        ambiguous += int(part[11]) == 0
    return mapped, ambiguous


def count_reads(index, files, threads):
    """(reads per gene, reads in total, reads counted, reads fitting several genes equally well)."""
    counts, total, mapped, ambiguous = {}, 0, 0, 0
    for path in files:  # mates are counted one by one, since they often lie on neighbouring genes
        command = [
            "minimap2",
            "-cx",
            "sr",
            "--frag=no",
            "--secondary=no",
            "-t",
            str(threads),
            str(index),
            str(path),
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
            # minimap2 says little on stderr, which cannot fill the pipe while stdout is read
            one, two = tally(process.stdout, counts)
            notes = process.stderr.read()
        seen = [int(x) for x in re.findall(r"mapped (\d+) sequences", notes)]
        if process.returncode or not seen:
            raise c.TableError(f"mapping {path} (minimap2) failed: {notes.strip()[-600:]}")
        total, mapped, ambiguous = total + sum(seen), mapped + one, ambiguous + two
    return counts, total, mapped, ambiguous
