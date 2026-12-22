# SPDX-License-Identifier: GPL-3.0-only
# Modified GenBank exporter derived from DRAM 1.4.6, see README.md.
import io
import time

from skbio import Sequence
from skbio.io import read as read_sequence, write as write_sequence


def make_gbk_from_gff_and_fasta(
    gff_loc="genes.gff", fasta_loc="scaffolds.fna", faa_loc="genes.faa", output_gbk=None
):
    """Convert DRAM's separate GFF and FASTA inputs, one scaffold at a time."""
    import os
    import tempfile
    from contextlib import suppress

    groups = {}
    with open(gff_loc) as gff:
        for line in gff:
            if line.startswith("##FASTA"):
                raise ValueError("Expected a separate FASTA file")
            if not line.strip() or line.startswith("#"):
                continue
            key, sep, _ = line.partition("\t")
            if not key or not sep:
                raise ValueError("Invalid GFF row")
            groups.setdefault(key, []).append(line)

    aa_records = {i.metadata["id"]: i for i in read_sequence(faa_loc, format="fasta")}

    def emit(out):
        seen = set()
        for record in read_sequence(fasta_loc, format="fasta"):
            key = record.metadata["id"]
            if key not in groups:
                continue
            if key in seen:
                raise ValueError("Duplicate FASTA identifier: " + key)
            seen.add(key)
            # Use the original scikit-bio parser on just this record.
            block = io.StringIO()
            block.write("##gff-version 3\n")
            block.writelines(groups[key])
            block.write("\n##FASTA\n")
            write_sequence((x for x in [record]), into=block, format="fasta")
            block.seek(0)
            seq = read_sequence(block, format="gff3", into=Sequence, seq_num=1)
            if seq.metadata["id"] != key:
                raise ValueError("Unexpected record: " + key)
            seq.metadata["LOCUS"] = {
                "locus_name": seq.metadata["id"],
                "size": len(seq),
                "unit": "bp",
                "mol_type": "DNA",
                "shape": "linear",
                "division": "ENV",
                "date": time.strftime("%d-%b-%Y").upper(),
            }
            seq_bounds = (
                seq.interval_metadata.lower_bound,
                seq.interval_metadata.upper_bound,
            )
            for interval in seq.interval_metadata.query([seq_bounds]):
                interval.metadata["gene"] = interval.metadata["ID"]
                if interval.metadata["ID"] in aa_records:
                    interval.metadata["translation"] = aa_records[interval.metadata["ID"]]
            seq.write(out, format="genbank")
        if len(seen) != len(groups) or not seen:
            raise ValueError("Missing FASTA records or empty GFF")

    if output_gbk is None:
        buffer = io.StringIO()
        emit(buffer)
        return buffer.getvalue()

    # Publish only after validation and a successful close.
    out = tempfile.NamedTemporaryFile(
        mode="w", dir=os.path.dirname(os.path.abspath(output_gbk)), delete=False
    )
    try:
        with out:
            emit(out)
        os.replace(out.name, output_gbk)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(out.name)
