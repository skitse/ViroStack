# DRAM 1.4.6 GBK export candidate B

Review material for [ViroStack #9](https://github.com/skitse/ViroStack/issues/9).
This alternative is self-contained. Do not stack it with the other proposal.
Nothing under this directory is invoked by ViroStack, and no installed package or environment lock is edited.

**B — ordered process pool.** A disposable SQLite index replaces a copy of the full
input per child. Spawn fresh interpreters, queue bounded batches and write in input order.
An interrupted pool retries once from a truncated temporary output with one worker.
Input and output errors propagate. Reserve temporary space for the index and staged file.
Duplicate protein identifiers also fail in this version.

The adapter passes the existing thread allowance to the writer. Automatic selection uses
one worker below 16,000 annotated records and at most two above that threshold (including
16,000). This is a provisional heuristic based on synthetic Windows measurements.
An explicit positive integer in `GBK_WRITERS` is bounded by the available CPUs, caller
allowance, task allocation if present, and number of batches. The parent also handles I/O.
The parallel regression needs at least two available CPUs. It verifies ordering with a
live parent thread, allocation limits and simulated pool failure. The current implementation
has not run on HPC or been benchmarked beyond four workers.

## Local comparison

Use a separate environment with DRAM's Python dependencies. Supply an unmodified
[annotate_bins.py at v1.4.6](https://github.com/BortonWrightonLabs/DRAM/blob/v1.4.6/mag_annotator/annotate_bins.py)
with LF endings. The builder checks the exact SHA-256 before using any source.
Run from this directory, with an absolute source path instead of the placeholder.

```console
python check_export.py /path/to/annotate_bins.py
python build_copy.py /path/to/annotate_bins.py new-review-directory
```

The first command runs isolated synthetic tests. The second optionally writes the two
candidate files for source review to a **new** directory. They belong together in the
same Python package. The directory alone is not an installation of DRAM.
The original file is read only. A different upstream version needs a fresh comparison.

Tests compare an ordered fixture to the original exporter, reverse the annotation groups,
check failure before publishing, and verify the version guard. The export assumes separate
plain text FASTA and GFF inputs with matching IDs. Missing or duplicate matching IDs fail.
Misordered inputs are paired by ID and can differ from the legacy ordinal behavior.
Check both annotation passes, final tables, output ordering, provenance and acceptance on
an isolated Linux run before considering a new environment revision. No change to scientific
settings, resource registration or acceptance checks is proposed.

## Origin

The exporter adapts [DRAM's GenBank serialization](https://github.com/BortonWrightonLabs/DRAM/blob/v1.4.6/mag_annotator/annotate_bins.py#L574-L630)
from the DRAM authors, modified 2026-12-15. See the [upstream license](https://github.com/BortonWrightonLabs/DRAM/blob/v1.4.6/LICENSE)
and the accompanying COPYING file. This proposed exporter is kept separate from the ViroStack runtime.
